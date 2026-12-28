"""
visualise.py
------------
Plotting helpers for checking the data by eye.

    plot_nodule(hu, mask, centre)   axial, coronal and sagittal slices through a point,
                                    with the mask outlined in red
"""

import matplotlib.pyplot as plt


def plot_nodule(hu, mask, centre, title=""):
    """Show the three planes through centre (z, y, x).

    Works on a whole 1 mm volume, or on a 64^3 patch with centre=(32, 32, 32)
    to check the crop is centred on the nodule.
    """
    z, y, x = [int(round(c)) for c in centre]
    views = {
        "axial":    (hu[z, :, :], mask[z, :, :]),
        "coronal":  (hu[:, y, :], mask[:, y, :]),
        "sagittal": (hu[:, :, x], mask[:, :, x]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, (img, m)) in zip(axes, views.items()):
        ax.imshow(img, cmap="gray", vmin=-1000, vmax=400)   # lung window
        if m.any():
            ax.contour(m, levels=[0.5], colors="red", linewidths=1)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    plt.show()
