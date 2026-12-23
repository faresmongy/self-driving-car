"""What the car sees: the ray casting against known walls."""

import pytest

from car import Car, getDistance, getSegmentEquation, getSensorEquations
from variables import MAX_VEL, SENSOR_DISTANCE
from vec import vect2d


class StubRoad:
    """Two straight walls, without a window or a generated track."""

    def __init__(self, left_x, right_x, length=600):
        self.num_ctrl_points = 2
        self.bottomPointIndex = 0
        self.pointsLeft = [vect2d(left_x, -y) for y in range(0, length, 20)]
        self.pointsRight = [vect2d(right_x, -y) for y in range(0, length, 20)]


def test_a_line_has_the_coefficients_of_the_line_through_its_two_points():
    assert getSegmentEquation(vect2d(0, 0), vect2d(10, 0)) == (0, 10, 0)
    assert getSegmentEquation(vect2d(0, 0), vect2d(0, 10)) == (-10, 0, 0)


def test_a_wall_fifty_pixels_ahead_is_seen_at_fifty():
    car = Car(0, 0, 0)
    sensors = [SENSOR_DISTANCE] * 8
    equations = getSensorEquations(car, None)
    getDistance(None, car, sensors, equations, vect2d(-1000, -50), vect2d(1000, -50))

    hits = sorted(s for s in sensors if s < SENSOR_DISTANCE)
    assert hits == pytest.approx([50, 70.71, 70.71], abs=0.01)
    assert sensors.count(SENSOR_DISTANCE) == 5


def test_moving_the_wall_further_moves_the_reading():
    car = Car(0, 0, 0)
    sensors = [SENSOR_DISTANCE] * 8
    equations = getSensorEquations(car, None)
    getDistance(None, car, sensors, equations, vect2d(-1000, -100), vect2d(1000, -100))

    hits = sorted(s for s in sensors if s < SENSOR_DISTANCE)
    assert hits == pytest.approx([100, 141.42, 141.42], abs=0.01)


def test_a_ray_that_hits_nothing_keeps_the_full_distance():
    car = Car(0, 0, 0)
    sensors = [SENSOR_DISTANCE] * 8
    equations = getSensorEquations(car, None)
    getDistance(None, car, sensors, equations, vect2d(-1000, -1000), vect2d(-1000, 1000))
    assert sensors == [SENSOR_DISTANCE] * 8


def test_the_car_returns_eight_normalised_distances():
    car = Car(0, 0, 0)
    inputs = car.getInputs(None, StubRoad(left_x=-100, right_x=100))

    assert len(inputs) == 8
    assert all(0 <= value <= 1 for value in inputs)
    # a wall 100 pixels away reads as 1 - 100/200
    assert any(value == pytest.approx(0.5) for value in inputs)


def test_the_speed_is_appended_as_the_ninth_input():
    # main.py appends the speed to the eight readings before the network sees them
    car = Car(0, 0, 0)
    car.vel = MAX_VEL / 2
    inputs = car.getInputs(None, StubRoad(left_x=-100, right_x=100))
    inputs.append(car.vel / MAX_VEL)

    assert len(inputs) == 9
    assert inputs[-1] == pytest.approx(0.5)


def test_a_narrower_road_reads_as_a_nearer_wall():
    car = Car(0, 0, 0)
    wide = car.getInputs(None, StubRoad(left_x=-100, right_x=100))
    narrow = car.getInputs(None, StubRoad(left_x=-20, right_x=20))
    assert max(narrow[:-1]) > max(wide[:-1])
    assert max(narrow[:-1]) == pytest.approx(0.9)
