"""The car's physics and its collision check."""

import pytest

from car import Car
from road import Road
from variables import (
    ACC_STRENGHT,
    BRAKE_STREGHT,
    FRICTION,
    MAX_VEL,
    STARTING_POS,
    TURN_VEL,
    WIN_HEIGHT,
    WIN_WIDTH,
)
from world import World


def commands(acc=False, brake=False, left=False, right=False):
    return [
        1.0 if acc else 0.0,
        1.0 if brake else 0.0,
        1.0 if left else 0.0,
        1.0 if right else 0.0,
    ]


def test_the_car_starts_at_half_speed_facing_up():
    car = Car(0, 0, 0)
    assert car.vel == pytest.approx(MAX_VEL / 2)
    assert car.rot == 0


def test_accelerating_adds_acc_strength_to_the_speed():
    car = Car(0, 0, 0)
    car.commands = commands(acc=True)
    car.move(None, 100)
    assert car.vel == pytest.approx(MAX_VEL / 2 + ACC_STRENGHT)


def test_doing_nothing_slows_the_car_by_friction():
    car = Car(0, 0, 0)
    car.commands = commands()
    car.move(None, 100)
    assert car.vel == pytest.approx(MAX_VEL / 2 + FRICTION)


def test_braking_slows_the_car_and_beats_accelerating():
    car = Car(0, 0, 0)
    # brake wins only when it is the stronger of the two outputs
    car.commands = [0.8, 1.0, 0.0, 0.0]
    car.move(None, 100)
    assert car.vel == pytest.approx(MAX_VEL / 2 - BRAKE_STREGHT)


def test_speed_never_goes_above_the_maximum():
    car = Car(0, 0, 0)
    car.vel = MAX_VEL
    car.commands = commands(acc=True)
    car.move(None, 100)
    assert car.vel == pytest.approx(MAX_VEL)


def test_speed_never_goes_below_zero():
    car = Car(0, 0, 0)
    car.vel = 0.2
    car.commands = commands(brake=True)
    car.move(None, 100)
    assert car.vel == 0


def test_steering_turns_the_car_by_turn_vel_degrees():
    left = Car(0, 0, 0)
    left.commands = commands(left=True)
    left.move(None, 100)
    assert left.rot == pytest.approx(-TURN_VEL)

    right = Car(0, 0, 0)
    right.commands = commands(right=True)
    right.move(None, 100)
    assert right.rot == pytest.approx(TURN_VEL)


def test_forward_movement_follows_the_heading():
    car = Car(0, 0, 0)
    car.commands = commands(acc=True)
    x, y = car.move(None, 100)
    assert x == pytest.approx(0)
    assert y == pytest.approx(-car.vel)

    turned = Car(0, 0, 0)
    turned.rot = 90
    turned.commands = commands()
    x, y = turned.move(None, 100)
    assert x == pytest.approx(turned.vel)
    assert y == pytest.approx(0, abs=1e-9)


def test_a_car_in_the_middle_of_the_road_does_not_collide():
    world = World(STARTING_POS, WIN_WIDTH, WIN_HEIGHT)
    road = Road(world)
    car = Car(0, 0, 0)
    assert car.detectCollision(road) is False


def test_a_car_sitting_on_the_road_border_collides():
    world = World(STARTING_POS, WIN_WIDTH, WIN_HEIGHT)
    road = Road(world)
    on_border = [Car(offset, 0, 0) for offset in (90, 95, 100, 105, 110)]
    assert any(car_on_border.detectCollision(road) for car_on_border in on_border) is True
