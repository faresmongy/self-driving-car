"""The four network outputs, turned into actions at the 0.5 threshold."""

from car import decodeCommand
from variables import ACC, BRAKE, TURN_LEFT, TURN_RIGHT


def outputs(acc=0.0, brake=0.0, left=0.0, right=0.0):
    return [acc, brake, left, right]


def test_accelerate_needs_a_value_above_the_threshold():
    assert decodeCommand(outputs(acc=0.51), ACC) is True
    assert decodeCommand(outputs(acc=0.5), ACC) is False
    assert decodeCommand(outputs(acc=0.49), ACC) is False


def test_brake_needs_a_value_above_the_threshold():
    assert decodeCommand(outputs(brake=0.51), BRAKE) is True
    assert decodeCommand(outputs(brake=0.5), BRAKE) is False


def test_accelerate_must_beat_brake_and_the_other_way_round():
    both = outputs(acc=0.7, brake=0.8)
    assert decodeCommand(both, ACC) is False
    assert decodeCommand(both, BRAKE) is True

    other = outputs(acc=0.9, brake=0.6)
    assert decodeCommand(other, ACC) is True
    assert decodeCommand(other, BRAKE) is False


def test_left_must_beat_right_and_the_other_way_round():
    turning_left = outputs(left=0.9, right=0.2)
    assert decodeCommand(turning_left, TURN_LEFT) is True
    assert decodeCommand(turning_left, TURN_RIGHT) is False

    turning_right = outputs(left=0.2, right=0.9)
    assert decodeCommand(turning_right, TURN_LEFT) is False
    assert decodeCommand(turning_right, TURN_RIGHT) is True

    tied = outputs(left=0.9, right=0.9)
    assert decodeCommand(tied, TURN_LEFT) is False
    assert decodeCommand(tied, TURN_RIGHT) is False


def test_a_quiet_network_does_nothing():
    quiet = outputs(0.4, 0.4, 0.4, 0.4)
    for command in (ACC, BRAKE, TURN_LEFT, TURN_RIGHT):
        assert decodeCommand(quiet, command) is False
