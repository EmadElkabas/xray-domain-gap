import numpy as np
from recall import best_ious, iou_matrix

A = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], float)


def test_iou_of_known_boxes():
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [50, 50, 60, 60]], float)
    assert np.allclose(iou_matrix(A[:1], b), [[1, 1 / 3, 0]])


def test_missed_and_empty():
    assert np.allclose(best_ious(A, A[:1]), [1, 0])
    assert np.allclose(best_ious(A, np.zeros((0, 4))), [0, 0])


def test_one_detection_cannot_match_two_screws():
    twins = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    assert sorted(best_ious(twins, A[:1])) == [0, 1]
