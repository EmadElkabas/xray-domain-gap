import numpy as np
from xray_sim import (DOMAINS, MU_METAL, SIZE, acquire, make_scene, render, screw_thickness)

GRAY = np.full((500, 700), 100, np.uint8)


def test_thickness_is_close_to_the_diameter():
    t = screw_thickness((320, 320), 0.0, 40.0, 2.0)
    row = t[320, 300:340]                       # shaft centre line
    assert 2 * 2.0 * 0.84 < row.min() and row.max() < 2 * 2.0 * 1.16


def test_acquire_recovers_line_integral_at_high_dose():
    p = np.full((200, 200), 1.5)
    assert abs(acquire(p, 1e6, np.random.default_rng(0)).mean() - 1.5) < 0.001


def test_boxes_are_inside_the_image():
    for seed in range(20):
        _, b = make_scene(GRAY, np.random.default_rng(seed))
        assert b.min() >= 0 and b.max() <= SIZE and (b[:, 2:] > b[:, :2]).all()


def test_metal_is_bright_after_log_and_dark_before():
    p, _ = make_scene(GRAY, np.random.default_rng(1))
    metal = p > p.min() + 4 * MU_METAL
    img = {d: render(p, d, np.random.default_rng(0)) for d in DOMAINS}
    assert img["unprocessed"][metal].mean() > img["unprocessed"][~metal].mean()
    assert img["intensity"][metal].mean() < img["intensity"][~metal].mean()
