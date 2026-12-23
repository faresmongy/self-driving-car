"""The fitness formula and the rules that remove a car."""

import pytest

from rules import fitness_gain, is_dead
from variables import BAD_GENOME_TRESHOLD, SCORE_VEL_MULTIPLIER


class FakeCar:
    def __init__(self, collides=False, vel=5.0):
        self.collides = collides
        self.vel = vel

    def detectCollision(self, road):
        return self.collides


def test_a_hundred_pixels_forward_is_one_point():
    gain = sum(fitness_gain(-i * 10, -(i - 1) * 10, 0) for i in range(1, 11))
    assert gain == pytest.approx(1.0)


def test_one_frame_of_ten_pixels_is_a_tenth_of_a_point():
    assert fitness_gain(-10, 0, 0) == pytest.approx(0.1)


def test_driving_backwards_loses_points():
    assert fitness_gain(10, 0, 0) == pytest.approx(-0.1)


def test_speed_adds_nothing_because_the_multiplier_is_zero():
    assert SCORE_VEL_MULTIPLIER == 0
    assert fitness_gain(-10, 0, 10) == fitness_gain(-10, 0, 0)


def test_the_first_ten_frames_never_kill_a_car():
    car = FakeCar(collides=True)
    assert is_dead(car, None, y=0, y_old=0, best_car_y=0, frame=10) is False


def test_a_collision_kills_a_car():
    assert is_dead(FakeCar(collides=True), None, 0, 0, 0, 11) is True


def test_a_car_two_hundred_pixels_behind_the_best_one_dies():
    # y_old is larger, so the car is moving forward and only the distance rule can kill it
    behind = BAD_GENOME_TRESHOLD + 1
    assert is_dead(FakeCar(), None, behind, 300, 0, 11) is True
    assert is_dead(FakeCar(), None, BAD_GENOME_TRESHOLD, 300, 0, 11) is False


def test_a_car_that_moves_backwards_dies():
    assert is_dead(FakeCar(), None, y=5, y_old=0, best_car_y=0, frame=11) is True


def test_a_car_that_stops_dies():
    assert is_dead(FakeCar(vel=0.05), None, 0, 0, 0, 11) is True
    assert is_dead(FakeCar(vel=0.1), None, 0, 0, 0, 11) is False


def test_a_car_that_is_fine_stays():
    assert is_dead(FakeCar(vel=5.0), None, y=-10, y_old=0, best_car_y=0, frame=11) is False
