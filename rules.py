"""The two rules the generation loop applies to a car: how it scores, and when it dies.

They live here rather than inline in main.py so they can be tested without a
window. main.py imports them and behaves exactly as before.
"""

from variables import BAD_GENOME_TRESHOLD, SCORE_VEL_MULTIPLIER


def fitness_gain(y, y_old, vel):
    """What one frame adds to a car's fitness.

    The screen's y grows downward, so driving forward makes (y - y_old) negative
    and the term positive: 0.01 of a point per pixel. The speed term is kept
    because it is in the original formula, but SCORE_VEL_MULTIPLIER is 0.00, so
    it adds nothing and the score is distance only.
    """
    return -(y - y_old) / 100 + vel * SCORE_VEL_MULTIPLIER


def is_dead(car, road, y, y_old, best_car_y, frame):
    """True when the car should be taken out of the generation.

    The first ten frames are exempt: before the car has moved, the collision
    check reports a hit at the starting position.
    """
    if frame <= 10:
        return False
    return bool(
        car.detectCollision(road)
        or y > best_car_y + BAD_GENOME_TRESHOLD
        or y > y_old
        or car.vel < 0.1
    )
