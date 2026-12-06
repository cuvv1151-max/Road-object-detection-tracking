"""CPU-only pinhole projection check using synthetic calibration."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def project(points, camera_from_ego, intrinsics, image_transform):
    camera = points @ camera_from_ego.T
    if np.any(camera[:, 2] <= 0):
        raise ValueError("Projection requires points in front of the camera.")
    pixels = camera[:, :3] @ (image_transform @ intrinsics).T
    return pixels[:, :2] / pixels[:, 2:3]


def main():
    # Ego coordinates are forward, left, up. Camera axes are right, down, forward.
    camera_from_ego = np.array([[0, -1, 0, 0], [0, 0, -1, 0],
                                [1, 0, 0, 0], [0, 0, 0, 1]])
    points = np.array([[10, -2, 0, 1]])
    intrinsics = np.array([[800., 0, 800], [0, 800, 450], [0, 0, 1]])
    resize_crop = np.array([[0.5, 0, -48], [0, 0.5, -33], [0, 0, 1]])
    shifted = intrinsics.copy()
    shifted[0, 2] += 20
    raw = project(points, camera_from_ego, intrinsics, np.eye(3))[0]
    baseline = project(points, camera_from_ego, intrinsics, resize_crop)[0]
    perturbed = project(points, camera_from_ego, shifted, resize_crop)[0]
    np.testing.assert_allclose(raw, [960, 450])
    np.testing.assert_allclose(baseline, [432, 192])
    np.testing.assert_allclose(perturbed - baseline, [10, 0])

    width, height = 704, 384
    figure = Image.new("RGB", (width, height + 90), "#142035")
    draw = ImageDraw.Draw(figure)
    draw.text((16, 12), "Synthetic camera projection | resized and cropped view",
              fill="white")
    draw.rectangle((0, 42, width - 1, height + 41), outline="#526983")
    for (x, y), color in [(baseline, "#50e3c2"), (perturbed, "#ffbe62")]:
        y += 42
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    draw.text((16, height + 56), "Green: baseline (432, 192)", fill="#50e3c2")
    draw.text((330, height + 56), "Orange: shifted (442, 192)", fill="#ffbe62")
    output = Path(__file__).with_name("camera_projection_check.png")
    figure.save(output)
    print(f"Raw {raw}; processed {baseline}; shifted {perturbed}. Saved {output.name}")


if __name__ == "__main__":
    main()
